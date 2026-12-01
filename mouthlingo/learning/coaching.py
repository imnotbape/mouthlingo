"""소리별 입모양 코칭: 어느 특징이 목표에서 어느 쪽으로 벗어났는지 보고 고칠 말을 고른다.

채점(decision)은 "얼마나 틀렸나"만 알려 준다. 여기서는 특징마다 부호 있는 거리
``d = (내 값 - 목표 평균) / 허용오차`` 를 보고 "무엇을 어떻게 고치면 되는지"를 문장으로 만든다.

* d > 0 이면 목표보다 크다 → 줄이라는 말, d < 0 이면 목표보다 작다 → 키우라는 말.
* 소리마다 같은 특징이라도 말이 다르다. 예) teeth 가 모자랄 때
  f·v 는 "윗니를 아랫입술에 살짝 대요", th 는 "혀끝을 윗니와 아랫니 사이로 살짝 내밀어요",
  이 는 "입꼬리를 당겨 윗니가 보이게 해요".
* 목표값은 넘겨받은 SoundTarget 을 그대로 쓰므로, 내 입모양을 등록했으면
  등록한 내 입모양 기준으로 코칭한다 (personal.personal_targets 가 만든 목표).

연습 중에는 HintTracker 가 한 줄 힌트를 주고(깜빡이지 않게 몇 프레임 이어질 때만 바꿈),
시도가 끝나면 coach_sound / coach_word 가 요약(고칠 점 최대 2개)을 만든다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mouthlingo.vision.decision import FEATURE_NAMES, MouthFeatures, SoundTarget

OUT = 1.0     # 허용오차 밖 → 고칠 점
MILD = 0.6    # 허용오차 안이지만 꽤 벗어남 → 통과했어도 "더 좋아지려면"
MAX_TIPS = 2
PERSONAL_MARK = "(내 입모양)"

# 특징별 기본 문장: (목표보다 클 때, 목표보다 작을 때)
GENERIC = {
    "opening": ("입을 조금 덜 벌려요", "입을 더 크게 벌려요"),
    "width": ("입꼬리에 힘을 빼고 덜 당겨요", "입꼬리를 옆으로 더 당겨요"),
    "roundness": ("입술을 둥글게 모으지 말고 힘을 빼요", "입술을 더 동그랗게 모아요"),
    "teeth": ("이를 덜 드러내요", "윗니가 보이게 해요"),
}

# 소리 묶음 → {(특징, "+"|"-"): 문장}. "+" 는 목표보다 클 때, "-" 는 작을 때.
_GROUPS: list[tuple[tuple[str, ...], dict[tuple[str, str], str]]] = [
    (("ko:a", "en:aa"), {
        ("opening", "-"): "턱을 아래로 내려 입을 위아래로 더 크게 벌려요",
        ("width", "+"): "옆으로 당기지 말고 세로로 벌려요",
        ("teeth", "+"): "입꼬리를 당기지 말고 턱을 내려요",
    }),
    (("ja:a",), {
        ("opening", "-"): "입을 자연스럽게 더 벌려요",
        ("opening", "+"): "한국어 '아'보다 조금 덜 벌려요",
    }),
    (("ko:eo",), {
        ("opening", "+"): "'아'보다 덜 벌려요",
        ("opening", "-"): "입을 조금 더 벌려요 ('아'의 반쯤)",
        ("roundness", "+"): "'오'가 되지 않게 입술을 모으지 말아요",
    }),
    (("ko:o", "ja:o"), {
        ("roundness", "-"): "입술을 동그랗게 모아요",
        ("width", "+"): "입꼬리를 가운데로 모아요",
        ("opening", "-"): "'우'보다 조금 더 벌려요",
        ("opening", "+"): "입을 덜 벌리고 입술을 둥글게 모아요",
    }),
    (("ja:o",), {
        ("roundness", "+"): "한국어 '오'보다 입술을 덜 내밀어요",
    }),
    (("ko:u", "en:uw", "en:w"), {
        ("roundness", "-"): "입술을 더 동그랗게 모아 앞으로 내밀어요",
        ("width", "+"): "입꼬리를 가운데로 더 모아요 (빨대를 무는 느낌)",
        ("opening", "+"): "입을 더 작게 오므려요",
    }),
    (("ko:eu",), {
        ("roundness", "+"): "입술을 내밀지 말고 평평하게 해요",
        ("width", "-"): "입꼬리를 옆으로 살짝 당겨요",
        ("opening", "+"): "입을 거의 닫아요",
    }),
    (("ja:u",), {
        ("roundness", "+"): "한국어 '우'처럼 내밀지 말고 입술 힘을 빼요",
        ("width", "-"): "입술을 앞으로 모으지 말고 편하게 둬요",
        ("width", "+"): "입꼬리를 너무 당기지 말아요",
    }),
    (("ko:i", "ja:i", "en:i"), {
        ("width", "-"): "입꼬리를 옆으로 더 당겨요 (살짝 웃듯이)",
        ("opening", "+"): "입을 덜 벌리고 윗니와 아랫니를 가깝게 해요",
        ("teeth", "-"): "입꼬리를 당겨 윗니가 보이게 해요",
        ("roundness", "+"): "입술을 모으지 말고 옆으로 펴요",
    }),
    (("ja:e", "en:e"), {
        ("opening", "-"): "입을 반쯤 벌려요",
        ("opening", "+"): "'아'가 되지 않게 조금 덜 벌려요",
        ("width", "-"): "입꼬리를 옆으로 살짝 당겨요",
    }),
    (("en:ae",), {
        ("opening", "-"): "턱을 내려 입을 크게 벌려요",
        ("width", "-"): "벌리면서 입꼬리도 옆으로 당겨요",
    }),
    (("en:ih",), {
        ("opening", "-"): "iː보다 힘을 빼고 조금 더 벌려요",
        ("width", "+"): "iː처럼 세게 당기지 말고 힘을 빼요",
    }),
    (("en:f", "en:v"), {
        ("teeth", "-"): "윗니를 아랫입술에 살짝 대요",
        ("opening", "+"): "입을 거의 닫고 윗니만 아랫입술에 올려요",
        ("roundness", "+"): "입술을 모으지 말고 아랫입술을 살짝 안으로 당겨요",
    }),
    (("en:th",), {
        ("teeth", "-"): "혀끝을 윗니와 아랫니 사이로 살짝 내밀어요",
        ("opening", "-"): "이 사이를 조금 벌려 혀끝이 보이게 해요",
        ("opening", "+"): "입을 덜 벌리고 혀끝만 살짝 내밀어요",
    }),
    (("en:s",), {
        ("teeth", "-"): "윗니와 아랫니를 가깝게 모아요",
        ("opening", "+"): "이를 거의 닫고 입술만 살짝 벌려요",
    }),
    (("en:r",), {
        ("roundness", "-"): "입술을 살짝 둥글게 앞으로 내밀어요",
        ("width", "+"): "입꼬리를 가운데로 모아요",
    }),
    (("en:l",), {
        ("opening", "-"): "입을 조금 벌리고 혀끝을 윗잇몸에 대요",
    }),
    (("ko:m", "ja:m", "en:p", "en:b"), {
        ("opening", "+"): "두 입술을 꼭 붙여요",
        ("roundness", "+"): "입술을 내밀지 말고 그냥 다물어요",
    }),
]
SOUND_TIPS: dict[str, dict[tuple[str, str], str]] = {}
for _ids, _tips in _GROUPS:
    for _sid in _ids:
        SOUND_TIPS.setdefault(_sid, {}).update(_tips)


def tip_text(sound_id: str, feature: str, too_big: bool) -> str:
    """소리·특징·방향에 맞는 고칠 말."""
    sign = "+" if too_big else "-"
    specific = SOUND_TIPS.get(sound_id, {}).get((feature, sign))
    if specific:
        return specific
    return GENERIC[feature][0 if too_big else 1]


@dataclass
class Tip:
    """고칠 점 하나."""

    sound_id: str
    label: str          # 소리 이름 (아, f ...)
    feature: str        # FEATURE_NAMES 중 하나
    too_big: bool       # True 면 목표보다 커서 줄여야 함
    deviation: float    # 부호 있는 거리 d (허용오차 배수)
    key: bool           # 그 소리의 핵심 특징인가
    text: str

    @property
    def code(self) -> str:
        """저장·통계용 짧은 코드. 예) "en:f teeth-" """
        return f"{self.sound_id} {self.feature}{'+' if self.too_big else '-'}"


@dataclass
class Coaching:
    """시도 한 번의 코칭 결과."""

    tips: list[Tip] = field(default_factory=list)
    personal: bool = False      # 등록한 내 입모양 기준인가
    word: bool = False          # 단어·문장이라 소리 이름을 앞에 붙임
    praise: str = ""

    @property
    def ok(self) -> bool:
        return not self.tips

    def lines(self) -> list[str]:
        """화면·Gemini 에 넘길 문장들."""
        if not self.tips:
            return [self.praise] if self.praise else []
        out = []
        for t in self.tips:
            out.append(f"‘{t.label}’ 부분: {t.text}" if self.word else t.text)
        return out

    def text(self) -> str:
        lines = self.lines()
        if not lines:
            return ""
        body = "\n".join(f"• {s}" for s in lines) if self.tips else lines[0]
        if self.personal:
            body += "\n(등록한 내 입모양 기준)"
        return body


def deviation(features, target: SoundTarget) -> np.ndarray:
    """부호 있는 거리 d. features 가 (T, 4) 면 프레임 평균."""
    x = features.to_array() if isinstance(features, MouthFeatures) else np.asarray(features, float)
    d = (x - target.mean) / target.tol
    return d.mean(axis=0) if d.ndim == 2 else d


def diagnose(features, target: SoundTarget, threshold: float = OUT,
             limit: int = MAX_TIPS) -> list[Tip]:
    """목표에서 threshold 배 넘게 벗어난 특징들 → 고칠 점 (핵심 특징 먼저, 많이 벗어난 순)."""
    d = deviation(features, target)
    key = set(target.key)
    found = []
    for i, name in enumerate(FEATURE_NAMES):
        if not np.isfinite(d[i]) or abs(d[i]) <= threshold:
            continue
        big = bool(d[i] > 0)
        found.append(Tip(target.sound_id, target.label, name, big, float(d[i]), name in key,
                         tip_text(target.sound_id, name, big)))
    found.sort(key=lambda t: (not t.key, -abs(t.deviation)))
    # 같은 말이 두 번 나오지 않게
    out, seen = [], set()
    for t in found:
        if t.text not in seen:
            out.append(t)
            seen.add(t.text)
    return out[:limit]


def is_personal(target: SoundTarget) -> bool:
    return PERSONAL_MARK in (target.note or "")


def _best_frames(x: np.ndarray, target: SoundTarget, frac: float = 0.3) -> np.ndarray:
    """가장 목표에 가까웠던 frac 만큼의 프레임 (최소 3장). 제일 잘 했을 때도 남는 문제를 본다."""
    if len(x) <= 3:
        return x
    z = (x - target.mean) / target.tol
    r = np.sqrt(np.mean(z**2, axis=1))
    k = max(3, int(round(len(x) * frac)))
    return x[np.argsort(r)[:k]]


def coach_sound(frames, target: SoundTarget, passed: bool) -> Coaching:
    """Lv1 소리 하나: 시도 동안의 프레임으로 요약 코칭."""
    x = np.asarray([f.to_array() if isinstance(f, MouthFeatures) else f for f in frames], float)
    personal = is_personal(target)
    if x.size == 0:
        return Coaching(personal=personal, praise="얼굴이 잘 보이게 카메라 정면에 앉아 주세요")
    best = _best_frames(x, target)
    tips = diagnose(best, target, threshold=OUT)
    if not tips and passed:
        tips = diagnose(best, target, threshold=MILD, limit=1)
        if tips:  # 통과는 했으니 "더 좋아지려면"
            tips[0].text = "더 좋아지려면 " + tips[0].text
    if not tips and not passed:
        # 순간순간은 맞았는데 유지를 못 한 경우
        return Coaching(personal=personal,
                        praise=f"‘{target.label}’ 모양은 맞았어요. 그 모양을 잠깐 더 유지해 봐요")
    return Coaching(tips, personal=personal,
                    praise=f"‘{target.label}’ 입모양이 목표와 잘 맞았어요")


def coach_word(seq, word_score, targets: dict[str, SoundTarget]) -> Coaching:
    """Lv2·3 단어·문장: DTW 구간마다 진단해서 가장 틀린 구간 최대 2개를 고른다."""
    x = np.asarray([f.to_array() if isinstance(f, MouthFeatures) else f for f in seq], float)
    segs = [s for s in word_score.segments if not s.key_ok or s.score < 70]
    segs.sort(key=lambda s: (s.key_ok, -s.distance))
    tips, personal = [], False
    for s in segs:
        t = targets[s.sound_id]
        personal = personal or is_personal(t)
        a, b = s.frames
        found = diagnose(x[a:b + 1], t, threshold=OUT, limit=1) or \
            diagnose(x[a:b + 1], t, threshold=MILD, limit=1)
        if found and (found[0].sound_id, found[0].text) not in {(f.sound_id, f.text) for f in tips}:
            tips.append(found[0])
        if len(tips) >= MAX_TIPS:
            break
    if not personal:
        personal = any(is_personal(targets[s.sound_id]) for s in word_score.segments)
    return Coaching(tips, personal=personal, word=True,
                    praise="모든 소리의 입모양이 좋았어요")


class HintTracker:
    """연습 중 한 줄 힌트. 깜빡이지 않게 같은 힌트가 stable 프레임 이어져야 바꾼다.

    부호 있는 거리 d 를 EMA(alpha)로 부드럽게 한 뒤 가장 큰 문제 하나를 고른다.
    목표가 바뀌면(단어에서 다음 소리) 처음부터 다시 잰다.
    """

    GOOD = "좋아요! 그대로 유지해요"

    def __init__(self, alpha: float = 0.3, stable: int = 6, threshold: float = OUT):
        self.alpha, self.stable, self.threshold = alpha, stable, threshold
        self.reset()

    def reset(self) -> None:
        self._sid: str | None = None
        self._d: np.ndarray | None = None
        self._cand = ""
        self._count = 0
        self.text = ""

    def update(self, mouth, target: SoundTarget) -> str:
        if target.sound_id != self._sid:
            self.reset()
            self._sid = target.sound_id
        if mouth is None:
            return self.text
        d = deviation(mouth, target)
        self._d = d if self._d is None else self.alpha * d + (1 - self.alpha) * self._d
        tips = diagnose(target.mean + self._d * target.tol, target, self.threshold, limit=1)
        cand = tips[0].text if tips else self.GOOD
        if cand == self._cand:
            self._count += 1
        else:
            self._cand, self._count = cand, 1
        if self._count >= self.stable:
            self.text = cand
        return self.text


__all__ = ["Coaching", "HintTracker", "SOUND_TIPS", "Tip", "coach_sound", "coach_word",
           "deviation", "diagnose", "tip_text"]

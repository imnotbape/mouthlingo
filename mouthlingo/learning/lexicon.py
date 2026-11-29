"""영어 발음 사전(CMU Pronouncing Dictionary)과 음소 → 입모양(viseme) 매핑.

CMU 사전은 영어 단어를 ARPAbet 음소(39개, 모음 뒤 숫자는 강세)로 적는다.
예: five → F AY1 V, very → V EH1 R IY0.

이 모듈은
  1) 사전을 읽고 (data/cmudict_subset.json, 있으면 cache/cmudict.dict 전체도),
  2) 음소마다 입모양 그룹(items.py의 open, spread, round ... 이름)과
     data/targets.json의 목표 소리 id 후보(en:f, en:aa ...)를 정해,
  3) 단어 → 채점용 viseme 단위 목록(어느 음소에서 왔는지 포함)을 만든다.

혀 뒤쪽·성문 소리(t, d, n, k, g, ng, h)는 입술 모양이 앞뒤 모음에 따라 바뀌어
따로 채점하지 않는다. 목표 소리가 targets.json에 아직 없는 음소(예: p, s)도
채점에서 빠지고, 목표가 추가되면 저절로 채점된다.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CACHE_DIR = Path(__file__).resolve().parents[2] / "cache"
SUBSET_PATH = DATA_DIR / "cmudict_subset.json"
FULL_DICT_PATH = CACHE_DIR / "cmudict.dict"

# ARPAbet → IPA (General American, 화면 표시용)
ARPABET_IPA = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "EH": "ɛ", "ER": "ɝ", "EY": "eɪ",
    "F": "f", "G": "ɡ", "HH": "h", "IH": "ɪ", "IY": "i", "JH": "dʒ", "K": "k",
    "L": "l", "M": "m", "N": "n", "NG": "ŋ", "OW": "oʊ", "OY": "ɔɪ", "P": "p",
    "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "UH": "ʊ", "UW": "u",
    "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}

# 음소 → 입모양 부분들 [(입모양 그룹, 목표 소리 id 후보 순서)].
# 이중모음(AY, AW, OY, EY, OW 중 앞 넷)은 두 입모양으로 나눈다. 빈 목록은 채점 안 함.
PHONEME_VISEMES: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    # 모음
    "AA": [("open", ("en:aa",))],
    "AE": [("open", ("en:ae", "en:aa"))],
    "AH": [("neutral", ("en:ah", "en:e"))],
    "AO": [("open", ("en:ao", "en:aa"))],
    "AW": [("open", ("en:aa",)), ("round", ("en:uh", "en:uw"))],
    "AY": [("open", ("en:aa",)), ("spread", ("en:i", "en:ih"))],
    "EH": [("spread", ("en:e",))],
    "ER": [("lip_round_r", ("en:er", "en:r"))],
    "EY": [("spread", ("en:e",)), ("spread", ("en:i", "en:ih"))],
    "IH": [("spread", ("en:ih", "en:i"))],
    "IY": [("spread", ("en:i",))],
    "OW": [("round", ("en:ow", "en:uw"))],
    "OY": [("round", ("en:ao", "en:ow", "en:uw")), ("spread", ("en:i", "en:ih"))],
    "UH": [("round", ("en:uh", "en:uw"))],
    "UW": [("round", ("en:uw",))],
    # 입술 소리
    "P": [("closed", ("en:p", "en:b", "en:m"))],
    "B": [("closed", ("en:b", "en:p", "en:m"))],
    "M": [("closed", ("en:m", "en:b", "en:p"))],
    "F": [("teeth_on_lip", ("en:f", "en:v"))],
    "V": [("teeth_on_lip", ("en:v", "en:f"))],
    "W": [("round", ("en:w", "en:uw"))],
    # 이·혀끝이 보이는 소리
    "TH": [("tongue_teeth", ("en:th",))],
    "DH": [("tongue_teeth", ("en:dh", "en:th"))],
    "S": [("teeth_close", ("en:s", "en:z"))],
    "Z": [("teeth_close", ("en:z", "en:s"))],
    "SH": [("teeth_close", ("en:sh", "en:s"))],
    "ZH": [("teeth_close", ("en:sh", "en:s"))],
    "CH": [("teeth_close", ("en:sh", "en:s"))],
    "JH": [("teeth_close", ("en:sh", "en:s"))],
    "R": [("lip_round_r", ("en:r",))],
    "L": [("tongue_up", ("en:l",))],
    "Y": [("spread", ("en:y", "en:i"))],
    # 입술 모양이 따로 없는 소리
    "T": [], "D": [], "N": [], "K": [], "G": [], "NG": [], "HH": [],
}

# 반드시 맞아야 하는 입모양 그룹 (한국어 화자가 자주 틀리는 입술·이 모양)
KEY_GROUPS = frozenset({
    "teeth_on_lip", "tongue_teeth", "closed", "lip_round_r", "tongue_up", "round", "teeth_close",
})

# 입모양 그룹별 한 줄 힌트
GROUP_HINTS = {
    "open": "입을 위아래로 크게 벌려요",
    "spread": "입꼬리를 옆으로 당겨요",
    "round": "입술을 둥글게 앞으로 내밀어요",
    "neutral": "입술에 힘을 빼고 턱만 살짝 내려요",
    "closed": "두 입술을 완전히 붙였다 떼요",
    "teeth_on_lip": "윗니를 아랫입술에 살짝 대요",
    "tongue_teeth": "혀끝을 윗니와 아랫니 사이로 살짝 내밀어요",
    "teeth_close": "이를 가깝게 모으고 입술은 살짝만 벌려요",
    "lip_round_r": "입술을 살짝 오므리고 혀끝은 어디에도 닿지 않게",
    "tongue_up": "혀끝을 윗잇몸에 대고 입은 벌린 채로",
}

_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)*")


def strip_stress(phoneme: str) -> str:
    """AY1 → AY. 모르는 음소면 ValueError."""
    base = phoneme.rstrip("012").upper()
    if base not in ARPABET_IPA:
        raise ValueError(f"ARPAbet 음소가 아닙니다: {phoneme}")
    return base


def tokenize(text: str) -> list[str]:
    """영어 문장 → 소문자 단어 목록 (아포스트로피 포함, 예: don't)."""
    return _WORD_RE.findall(text.lower().replace("’", "'"))


def parse_cmudict(lines) -> dict[str, list[list[str]]]:
    """cmudict.dict 형식(``word P1 P2 ...``, 변이형은 ``word(2)``, ``#`` 뒤는 주석)을 읽는다."""
    out: dict[str, list[list[str]]] = {}
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith(";;;"):
            continue
        head, *phones = line.split()
        if not phones:
            continue
        word = re.sub(r"\(\d+\)$", "", head).lower()
        out.setdefault(word, []).append(phones)
    return out


# ---------------------------------------------------------------- 사전
class Lexicon:
    """단어 → 발음(ARPAbet 음소 목록) 사전.

    words: {소문자 단어: [[음소, ...], ...]} — 첫 발음이 기본.
    fallback: 단어가 없을 때 찾아볼 cmudict.dict 경로 (처음 필요할 때 읽음).
    """

    def __init__(self, words: dict[str, list[list[str]]] | None = None,
                 fallback: str | Path | None = None):
        self._words = {w.lower(): [list(p) for p in prons] for w, prons in (words or {}).items()}
        self._fallback = Path(fallback) if fallback else None
        self._full: dict[str, list[list[str]]] | None = None

    @classmethod
    def from_json(cls, path: str | Path = SUBSET_PATH, fallback: str | Path | None = None) -> "Lexicon":
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(doc["words"], fallback)

    @classmethod
    def from_cmudict(cls, path: str | Path = FULL_DICT_PATH) -> "Lexicon":
        with open(path, encoding="utf-8") as f:
            return cls(parse_cmudict(f))

    @classmethod
    def default(cls) -> "Lexicon":
        """data/cmudict_subset.json (+ cache/cmudict.dict가 받아져 있으면 없는 단어를 거기서)."""
        fallback = FULL_DICT_PATH if FULL_DICT_PATH.exists() else None
        if SUBSET_PATH.exists():
            return cls.from_json(SUBSET_PATH, fallback)
        return cls({}, fallback)

    def __len__(self) -> int:
        return len(self._words)

    def __contains__(self, word: str) -> bool:
        return self.pronunciations(word) != []

    def _full_dict(self) -> dict[str, list[list[str]]]:
        if self._full is None:
            self._full = {}
            if self._fallback and self._fallback.exists():
                with open(self._fallback, encoding="utf-8") as f:
                    self._full = parse_cmudict(f)
        return self._full

    def pronunciations(self, word: str) -> list[list[str]]:
        """단어의 모든 발음. 없으면 빈 목록."""
        w = word.lower()
        if w in self._words:
            return self._words[w]
        if self._fallback is not None:
            return self._full_dict().get(w, [])
        return []

    def phonemes(self, word: str, variant: int = 0, stress: bool = False) -> list[str]:
        """단어의 발음 하나. 사전에 없으면 KeyError."""
        prons = self.pronunciations(word)
        if not prons:
            raise KeyError(f"발음 사전에 없는 단어입니다: {word}")
        phones = prons[min(variant, len(prons) - 1)]
        return list(phones) if stress else [strip_stress(p) for p in phones]

    def words(self) -> dict[str, list[list[str]]]:
        """사전 내용 (복사본, 부분 사전 저장용)."""
        return {w: [list(p) for p in prons] for w, prons in self._words.items()}


# ---------------------------------------------------------------- 음소 → viseme
@dataclass
class VisemeUnit:
    """채점용 viseme 한 칸. 같은 소리가 이어진 음소는 한 칸으로 합친다."""

    sound_id: str            # data/targets.json의 소리 id (예: en:f)
    group: str               # 입모양 그룹 (예: teeth_on_lip)
    phonemes: list[int]      # 이 칸이 맡는 음소 위치 (단어 음소 목록 기준)
    key: bool = False

    @property
    def hint(self) -> str:
        return GROUP_HINTS.get(self.group, "")


@dataclass
class PhonemePlan:
    """단어 하나의 음소와 채점용 viseme 칸."""

    word: str
    phonemes: list[str]                       # 강세 뺀 ARPAbet
    units: list[VisemeUnit] = field(default_factory=list)
    unscored: list[int] = field(default_factory=list)  # 채점에서 빠진 음소 위치

    @property
    def visemes(self) -> list[str]:
        """score_word에 넘길 소리 id 목록."""
        return [u.sound_id for u in self.units]

    @property
    def key(self) -> list[int]:
        """score_word에 넘길 핵심 칸 위치."""
        return [k for k, u in enumerate(self.units) if u.key]

    @property
    def groups(self) -> list[str]:
        """입모양 그룹 이름 목록 (items.py의 key_visemes와 같은 이름)."""
        return [u.group for u in self.units]

    @property
    def ipa(self) -> str:
        return "/" + "".join(ARPABET_IPA[p] for p in self.phonemes) + "/"

    def phoneme_label(self, unit: VisemeUnit) -> str:
        """칸이 맡은 음소를 '/f/ (F)'처럼 보여 준다."""
        ph = [self.phonemes[i] for i in unit.phonemes]
        return "/" + "".join(ARPABET_IPA[p] for p in ph) + "/ (" + " ".join(ph) + ")"


def pick_sound(candidates, available) -> str | None:
    """후보 중 targets에 있는 첫 소리 id. available이 None이면 첫 후보."""
    if available is None:
        return candidates[0] if candidates else None
    for sid in candidates:
        if sid in available:
            return sid
    return None


def plan_phonemes(phonemes: list[str], available=None, word: str = "") -> PhonemePlan:
    """ARPAbet 음소 목록 → 채점용 viseme 칸.

    available: 쓸 수 있는 소리 id 모음(보통 load_targets()의 키). None이면 첫 후보를 쓴다.
    같은 소리가 연달아 나오면 한 칸으로 합친다. 핵심 그룹(KEY_GROUPS)인 칸이 핵심이고,
    핵심 칸이 하나도 없으면 모든 칸을 핵심으로 본다 (예: bat → æ 하나).
    """
    phones = [strip_stress(p) for p in phonemes]
    plan = PhonemePlan(word=word, phonemes=phones)
    for i, ph in enumerate(phones):
        parts = PHONEME_VISEMES[ph]
        scored = False
        for group, candidates in parts:
            sid = pick_sound(candidates, available)
            if sid is None:
                continue
            scored = True
            last = plan.units[-1] if plan.units else None
            if last is not None and last.sound_id == sid:
                if i not in last.phonemes:
                    last.phonemes.append(i)
                continue
            plan.units.append(VisemeUnit(sid, group, [i], group in KEY_GROUPS))
        if not scored:
            plan.unscored.append(i)
    if plan.units and not any(u.key for u in plan.units):
        for u in plan.units:
            u.key = True
    return plan


def plan_word(word: str, lexicon: Lexicon | None = None, available=None,
              variant: int = 0) -> PhonemePlan:
    """영어 단어 → PhonemePlan (CMU 사전으로 음소를 찾는다)."""
    lexicon = lexicon or Lexicon.default()
    return plan_phonemes(lexicon.phonemes(word, variant), available, word=word.lower())


def text_groups(text: str, lexicon: Lexicon | None = None) -> list[str]:
    """영어 문장 → 입모양 그룹 목록 (단어 사이에서도 같은 그룹이 이어지면 합침)."""
    lexicon = lexicon or Lexicon.default()
    groups: list[str] = []
    for word in tokenize(text):
        for g in plan_word(word, lexicon).groups:
            if not groups or groups[-1] != g:
                groups.append(g)
    return groups

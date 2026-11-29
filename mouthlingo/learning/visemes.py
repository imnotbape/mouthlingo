"""글자 → 입모양 그룹 목록 (한국어 한글, 일본어 가나, 영어는 CMU 사전).

Lv3 문장 문항의 key_visemes를 만들 때 쓴다. 그룹 이름은 items.py와 같다
(open, spread, round, neutral, closed, teeth_on_lip ...). 같은 그룹이 이어지면 하나로 합친다.

한국어: 모음마다 한 칸, 초성·받침의 ㅁ·ㅂ·ㅃ·ㅍ는 입술을 붙이는 closed 칸.
  ㅏ·ㅑ open, ㅓ·ㅕ·ㅡ neutral, ㅗ·ㅛ·ㅜ·ㅠ round, ㅣ·ㅐ·ㅔ·ㅒ·ㅖ spread,
  이중모음(ㅘ, ㅝ, ㅟ, ㅢ ...)은 두 칸.
일본어: 가나마다 모음 한 칸 (あ open, い·え spread, う neutral(평순), お round),
  ま·ば·ぱ행은 앞에 closed, ん은 뒤가 ま·ば·ぱ행일 때만 closed. っ·ー는 칸을 늘리지 않는다.
"""
from __future__ import annotations

import unicodedata

from mouthlingo.learning.levels import check_language

# ---------------------------------------------------------------- 한국어
_KO_MEDIAL = [  # 유니코드 중성 순서
    ["open"], ["spread"], ["open"], ["spread"], ["neutral"], ["spread"], ["neutral"],
    ["spread"], ["round"], ["round", "open"], ["round", "spread"], ["round", "spread"],
    ["round"], ["round"], ["round", "neutral"], ["round", "spread"], ["round", "spread"],
    ["round"], ["neutral"], ["neutral", "spread"], ["spread"],
]
_KO_CLOSED_INITIAL = {6, 7, 8, 17}            # ㅁ ㅂ ㅃ ㅍ
_KO_CLOSED_FINAL = {10, 16, 17, 18, 26}       # ㄻ ㅁ ㅂ ㅄ ㅍ


def _push(out: list[str], group: str) -> None:
    if not out or out[-1] != group:
        out.append(group)


def hangul_groups(text: str) -> list[str]:
    """한글 문장 → 입모양 그룹 목록. 한글 음절이 아닌 글자는 건너뛴다."""
    out: list[str] = []
    for ch in text:
        code = ord(ch) - 0xAC00
        if not 0 <= code < 11172:
            continue
        initial, medial, final = code // 588, (code % 588) // 28, code % 28
        if initial in _KO_CLOSED_INITIAL:
            _push(out, "closed")
        for g in _KO_MEDIAL[medial]:
            _push(out, g)
        if final in _KO_CLOSED_FINAL:
            _push(out, "closed")
    return out


def hangul_syllables(text: str) -> int:
    return sum(1 for ch in text if 0xAC00 <= ord(ch) <= 0xD7A3)


# ---------------------------------------------------------------- 일본어
_JA_VOWEL_GROUP = {"A": "open", "I": "spread", "U": "neutral", "E": "spread", "O": "round"}
_JA_CLOSED_ROWS = ("M", "B", "P", "V")


def to_hiragana(text: str) -> str:
    """가타카나를 히라가나로 (ァ~ヶ만, ー 등은 그대로)."""
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in text)


def _kana_romaji(ch: str) -> str | None:
    """'か' → 'KA', 'ゃ' → 'SMALL YA', 'ん' → 'N'. 가나가 아니면 None."""
    name = unicodedata.name(ch, "")
    prefix = "HIRAGANA LETTER "
    if not name.startswith(prefix):
        return None
    return name[len(prefix):]


def is_kana(text: str) -> bool:
    """공백·문장부호를 빼면 모두 가나인지."""
    for ch in to_hiragana(text):
        if ch.isspace() or unicodedata.category(ch).startswith("P") or ch == "ー":
            continue
        if _kana_romaji(ch) is None:
            return False
    return True


def kana_morae(text: str) -> int:
    """박(모라) 수: 작은 ゃゅょぁぃぅぇぉ는 앞 글자에 붙는다."""
    n = 0
    for ch in to_hiragana(text):
        r = _kana_romaji(ch)
        if r is None and ch != "ー":
            continue
        if r is not None and r.startswith("SMALL ") and r != "SMALL TU":
            continue
        n += 1
    return n


def kana_groups(text: str) -> list[str]:
    """가나 문장 → 입모양 그룹 목록."""
    kana = [r for r in (_kana_romaji(c) for c in to_hiragana(text)) if r is not None]
    out: list[str] = []
    for i, r in enumerate(kana):
        if r == "SMALL TU":
            continue
        if r == "N":
            nxt = next((k for k in kana[i + 1:] if not k.startswith("SMALL")), "")
            if nxt.startswith(_JA_CLOSED_ROWS):
                _push(out, "closed")
            continue
        if r.startswith("SMALL "):
            # きゃ·ふぁ처럼 앞 소리의 모음을 바꾼다
            g = _JA_VOWEL_GROUP.get(r[-1])
            if g and out:
                if out[-1] != g:
                    out[-1] = g
                    if len(out) >= 2 and out[-2] == g:
                        out.pop()
            continue
        if r.startswith(_JA_CLOSED_ROWS):
            _push(out, "closed")
        g = _JA_VOWEL_GROUP.get(r[-1])
        if g:
            _push(out, g)
    return out


# ---------------------------------------------------------------- 공통
def text_groups(language: str, text: str, reading: str = "", lexicon=None) -> list[str]:
    """언어별 글자 → 입모양 그룹. 일본어는 reading(가나 읽기)을 쓴다."""
    check_language(language)
    if language == "ko":
        return hangul_groups(text)
    if language == "ja":
        return kana_groups(reading or text)
    from mouthlingo.learning.lexicon import text_groups as english_groups
    return english_groups(text, lexicon)

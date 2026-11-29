"""CMU 사전 음소 → 입모양 매핑, 음소 구간 피드백, Tatoeba 문장 데이터 테스트."""
import json
from pathlib import Path

import numpy as np
import pytest

from mouthlingo.learning.items import all_items, get_items
from mouthlingo.learning.lexicon import (
    ARPABET_IPA, GROUP_HINTS, PHONEME_VISEMES, SUBSET_PATH, Lexicon, parse_cmudict,
    plan_phonemes, plan_word, strip_stress, text_groups, tokenize,
)
from mouthlingo.learning.levels import Level
from mouthlingo.learning.phoneme_score import score_phonemes
from mouthlingo.learning.sentences import load_sentences
from mouthlingo.learning.visemes import hangul_groups, is_kana, kana_groups, kana_morae
from mouthlingo.vision.decision import load_targets, load_words

DATA = Path(__file__).resolve().parents[1] / "data"
ITEM_GROUPS = set(GROUP_HINTS)

SAMPLE_DICT = """\
;;; comment
fan F AE1 N
pan P AE1 N
five F AY1 V
very V EH1 R IY0
read R EH1 D
read(2) R IY1 D # 변이형
""".splitlines()


@pytest.fixture
def lex():
    return Lexicon(parse_cmudict(SAMPLE_DICT))


@pytest.fixture(scope="module")
def targets():
    return load_targets()


# ---------------------------------------------------------------- 사전
def test_parse_cmudict_variants_and_comments(lex):
    assert lex.phonemes("FAN") == ["F", "AE", "N"]
    assert lex.phonemes("fan", stress=True) == ["F", "AE1", "N"]
    assert lex.pronunciations("read") == [["R", "EH1", "D"], ["R", "IY1", "D"]]
    assert lex.phonemes("read", variant=1) == ["R", "IY", "D"]
    assert "zebra" not in lex
    with pytest.raises(KeyError):
        lex.phonemes("zebra")


def test_strip_stress_and_tables():
    assert strip_stress("ay1") == "AY"
    with pytest.raises(ValueError):
        strip_stress("XX")
    assert set(PHONEME_VISEMES) == set(ARPABET_IPA)  # ARPAbet 39음소 모두
    assert len(ARPABET_IPA) == 39
    for parts in PHONEME_VISEMES.values():
        for group, candidates in parts:
            assert group in ITEM_GROUPS and candidates


def test_tokenize():
    assert tokenize("Don't slam the door!") == ["don't", "slam", "the", "door"]


def test_subset_file_covers_app_words():
    lex = Lexicon.from_json(SUBSET_PATH)
    doc = json.loads(SUBSET_PATH.read_text(encoding="utf-8"))
    assert "Carnegie Mellon" in doc["_license"]
    for w in ["fan", "pan", "think", "sink", "light", "right", "very", "berry", "five"]:
        assert w in lex, w
    for s in load_sentences(language="en"):
        for w in tokenize(s.text):
            assert w in lex, (s.text, w)


# ---------------------------------------------------------------- 음소 → viseme
def test_plan_reproduces_words_json(targets):
    """CMU 사전으로 만든 viseme 순서·핵심 위치가 손으로 적은 words.json과 같다."""
    words = load_words()
    used = {sid for w, d in words.items() if w.startswith("en:") for sid in d["visemes"]}
    available = {k: v for k, v in targets.items() if k in used}
    lex = Lexicon.from_json(SUBSET_PATH)
    for wid, d in words.items():
        if not wid.startswith("en:"):
            continue
        plan = plan_word(wid[3:], lex, available)
        assert plan.visemes == d["visemes"], wid
        assert plan.key == d["key"], wid


def test_plan_merges_and_skips():
    plan = plan_phonemes(["F", "AY1", "V"], word="five")
    assert plan.visemes == ["en:f", "en:aa", "en:i", "en:v"]
    assert [u.phonemes for u in plan.units] == [[0], [1], [1], [2]]  # AY → 두 칸
    assert plan.groups == ["teeth_on_lip", "open", "spread", "teeth_on_lip"]
    assert plan.ipa == "/faɪv/"

    plan = plan_phonemes(["P", "AE", "N"], available={"en:ae"})
    assert plan.visemes == ["en:ae"]          # 목표가 없는 p와 입술 모양 없는 n은 빠진다
    assert plan.unscored == [0, 2]
    assert plan.key == [0]                     # 핵심 칸이 없으면 전부 핵심

    plan = plan_phonemes(["IY", "IY"], available={"en:i"})
    assert len(plan.units) == 1 and plan.units[0].phonemes == [0, 1]


def test_english_text_groups(lex):
    assert text_groups("fan pan", lex) == ["teeth_on_lip", "open", "closed", "open"]


# ---------------------------------------------------------------- 음소 구간 피드백
def _frames(targets, sids, n=6, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    seq = np.concatenate([np.tile(targets[s].mean, (n, 1)) for s in sids])
    return seq + rng.normal(0, noise, seq.shape)


def test_score_phonemes_perfect(targets, lex):
    result = score_phonemes(_frames(targets, ["en:f", "en:ae"]), "fan", targets, lex)
    assert result.passed
    assert result.worst is None
    assert "좋아요" in result.summary()
    assert [f.label for f in result.feedback] == ["/f/ (F)", "/æ/ (AE)"]


def test_score_phonemes_points_to_wrong_phoneme(targets, lex):
    """f 대신 입을 벌리면 /f/ 구간을 짚고, 윗니를 대라고 알려 준다."""
    wrong = _frames(targets, ["en:aa", "en:ae"])
    result = score_phonemes(wrong, "fan", targets, lex)
    assert not result.passed
    worst = result.worst
    assert worst.unit.sound_id == "en:f"
    assert worst.label == "/f/ (F)"
    assert worst.worst_feature == "teeth"
    assert "윗니" in worst.message
    assert "/f/ (F)" in result.summary()


def test_score_phonemes_no_scorable_units(lex):
    with pytest.raises(ValueError):
        score_phonemes(np.zeros((5, 4)), "fan", {}, lex)


# ---------------------------------------------------------------- 한글·가나 → viseme
def test_hangul_groups():
    assert hangul_groups("오이") == ["round", "spread"]
    assert hangul_groups("바다") == ["closed", "open"]
    assert hangul_groups("감사") == ["open", "closed", "open"]   # 받침 ㅁ
    assert hangul_groups("와") == ["round", "open"]               # 이중모음
    assert hangul_groups("우유, 우!") == ["round"]


def test_kana_groups():
    assert kana_groups("あおい") == ["open", "round", "spread"]
    assert kana_groups("さんぽ") == ["open", "closed", "round"]   # ん + ぽ → 입술 붙임
    assert kana_groups("きゃく") == ["open", "neutral"]           # 작은 ゃ가 모음을 바꿈
    assert kana_groups("ちょっと") == ["round"]
    assert kana_groups("パーフェクト") == ["closed", "open", "spread", "neutral", "round"]
    assert kana_morae("ちょっと") == 3
    assert is_kana("こんにちは。") and not is_kana("今日は")


# ---------------------------------------------------------------- Tatoeba 문장
def test_sentences_file_and_attribution():
    doc = json.loads((DATA / "sentences.json").read_text(encoding="utf-8"))
    assert "CC BY 2.0 FR" in doc["_license"]
    sentences = load_sentences()
    for lang in ("ko", "ja", "en"):
        assert len([s for s in sentences if s.lang == lang]) >= 20, lang
    for s in sentences:
        assert s.id.startswith(f"{s.lang}-t-tb{s.tatoeba_id}")
        assert 3 <= len(s.visemes) <= 12
        assert set(s.visemes) <= ITEM_GROUPS
        assert s.translation and s.translation_id
        assert f"#{s.tatoeba_id}" in s.attribution()
        assert s.url.endswith(str(s.tatoeba_id))
        if s.lang == "ja":
            assert s.reading and is_kana(s.reading)


def test_sentences_visemes_match_converters():
    lex = Lexicon.from_json(SUBSET_PATH)
    for s in load_sentences():
        if s.lang == "ko":
            assert list(s.visemes) == hangul_groups(s.text)
        elif s.lang == "ja":
            assert list(s.visemes) == kana_groups(s.reading)
        else:
            assert list(s.visemes) == text_groups(s.text, lex)


def test_sentence_items_are_level3_with_source():
    tatoeba = [it for it in all_items() if "tatoeba" in it.tags]
    assert len(tatoeba) == len(load_sentences())
    for it in tatoeba:
        assert it.level == Level.SENTENCE
        assert it.source.startswith("Tatoeba #")
        assert it.meaning
    en3 = get_items("en", Level.SENTENCE)
    assert en3[0].id == "en-t-thankyou"   # 직접 고른 문항이 먼저
    assert any("tatoeba" in it.tags for it in en3)


def test_sentence_items_map_to_lesson_sounds():
    """Tatoeba 문항의 입모양 이름이 레슨 진행기에서 모두 목표 소리로 바뀐다."""
    from mouthlingo.learning.lesson import item_sounds

    targets = load_targets()
    for it in all_items():
        if "tatoeba" in it.tags:
            sounds = item_sounds(it, targets)
            assert sounds and all(s in targets for s in sounds), it.id


def test_lesson_page_shows_tatoeba_source():
    """레슨 화면 출처 한 줄: Tatoeba 문장 링크와 라이선스 링크가 들어간다."""
    pytest.importorskip("PySide6")
    from mouthlingo.ui.lesson_page import source_html

    it = next(it for it in all_items() if "tatoeba" in it.tags)
    line = source_html(it)
    tid = it.id.split("tb", 1)[1]
    assert line.startswith("출처: ")
    assert f'href="https://tatoeba.org/sentences/show/{tid}"' in line
    assert "creativecommons.org/licenses/by/2.0/fr" in line
    assert source_html(get_items("en", Level.WORD)[0]) == ""

"""언어별 연습 문항 목록.

입모양으로 구별되는 최소 대립쌍(fan/pan, 오이/어이 등)을 중심으로 고른다.
key_visemes는 채점 때 반드시 확인할 핵심 입모양 이름이다.

입모양 이름:
  open          입 크게 벌림 (아)
  spread        입꼬리 옆으로 (이)
  round         입술 둥글게 내밂 (오, 우)
  neutral       힘 뺀 중립 (어, 으)
  closed        두 입술 붙임 (p, b, m, ㅂ, ㅁ)
  teeth_on_lip  윗니가 아랫입술에 닿음 (f, v)
  tongue_teeth  혀끝이 이 사이로 보임 (th)
  teeth_close   이를 가깝게, 입술 살짝 벌림 (s, z)
  lip_round_r   입술 살짝 오므림 (r)
  tongue_up     혀끝을 윗잇몸에, 입 벌어짐 (l)
"""
from dataclasses import dataclass, field

from mouthlingo.learning.levels import Level, check_language


@dataclass(frozen=True)
class Item:
    """연습 문항 하나."""

    id: str                     # 전체에서 유일한 문항 id, 예: "en-w-fan"
    language: str               # ko / ja / en
    level: Level
    text: str                   # 화면에 보여 줄 글자
    reading: str = ""           # 발음 표기(로마자, IPA 등)
    key_visemes: tuple = ()     # 핵심 입모양 순서
    pair: str | None = None     # 최소 대립쌍 상대 문항 id
    hint: str = ""              # 한 줄 입모양 힌트
    tags: tuple = field(default_factory=tuple)
    meaning: str = ""           # 뜻(번역), Tatoeba 문장에 있음
    source: str = ""            # 출처 표기, Tatoeba 문장은 반드시 보여 줘야 함


def _i(id, language, level, text, reading, visemes, hint="", pair=None):
    return Item(id=id, language=language, level=Level(level), text=text,
                reading=reading, key_visemes=tuple(visemes), pair=pair, hint=hint)


_BUILTIN: tuple[Item, ...] = (
    # ---------------- 한국어 ----------------
    _i("ko-s-a", "ko", 1, "아", "a", ["open"], "입을 위아래로 크게 벌려요"),
    _i("ko-s-i", "ko", 1, "이", "i", ["spread"], "입꼬리를 옆으로 당겨요"),
    _i("ko-s-u", "ko", 1, "우", "u", ["round"], "입술을 동그랗게 앞으로 내밀어요", "ko-s-eu"),
    _i("ko-s-eu", "ko", 1, "으", "eu", ["neutral"], "입술을 내밀지 말고 옆으로 살짝", "ko-s-u"),
    _i("ko-s-o", "ko", 1, "오", "o", ["round"], "입술을 둥글게 모아요", "ko-s-eo"),
    _i("ko-s-eo", "ko", 1, "어", "eo", ["neutral"], "입술을 모으지 말고 턱만 내려요", "ko-s-o"),
    _i("ko-w-oi", "ko", 2, "오이", "oi", ["round", "spread"], "둥글게 → 옆으로", "ko-w-eoi"),
    _i("ko-w-eoi", "ko", 2, "어이", "eoi", ["neutral", "spread"], "중립 → 옆으로", "ko-w-oi"),
    _i("ko-w-uyu", "ko", 2, "우유", "uyu", ["round", "round"], "두 번 모두 입술을 내밀어요"),
    _i("ko-w-ima", "ko", 2, "이마", "ima", ["spread", "closed", "open"], "ㅁ에서 입술을 꼭 붙여요"),
    _i("ko-w-bada", "ko", 2, "바다", "bada", ["closed", "open", "open"], "ㅂ에서 입술을 붙였다 떼요"),
    _i("ko-w-moja", "ko", 2, "모자", "moja", ["closed", "round", "open"], "ㅁ → 둥글게 → 크게"),
    _i("ko-t-uyu", "ko", 3, "우유를 마셔요", "uyureul masyeoyo",
       ["round", "round", "closed", "open"], "'우'에서 입술을 충분히 내밀어요"),
    _i("ko-t-oi", "ko", 3, "오이가 맛있어요", "oiga masisseoyo",
       ["round", "spread", "closed", "open"], "'오'와 '어'를 입술로 구별해요"),
    _i("ko-t-annyeong", "ko", 3, "안녕하세요", "annyeonghaseyo",
       ["open", "neutral", "open", "spread"], "모음마다 입을 분명하게"),

    # ---------------- 일본어 ----------------
    _i("ja-s-a", "ja", 1, "あ", "a", ["open"], "한국어 '아'보다 조금 덜 벌려요"),
    _i("ja-s-i", "ja", 1, "い", "i", ["spread"], "입꼬리를 옆으로"),
    _i("ja-s-u", "ja", 1, "う", "u", ["neutral"], "한국어 '우'처럼 내밀지 말아요 (평순)", "ko-s-u"),
    _i("ja-s-e", "ja", 1, "え", "e", ["spread"], "'이'보다 턱을 조금 내려요"),
    _i("ja-s-o", "ja", 1, "お", "o", ["round"], "입술을 가볍게 둥글게"),
    _i("ja-w-aoi", "ja", 2, "あおい", "aoi", ["open", "round", "spread"], "크게 → 둥글게 → 옆으로"),
    _i("ja-w-ai", "ja", 2, "あい", "ai", ["open", "spread"], "크게 → 옆으로"),
    _i("ja-w-ue", "ja", 2, "うえ", "ue", ["neutral", "spread"], "う는 입술을 내밀지 않아요", "ja-w-ie"),
    _i("ja-w-ie", "ja", 2, "いえ", "ie", ["spread", "spread"], "い → え 턱만 조금 내려요", "ja-w-ue"),
    _i("ja-w-ooi", "ja", 2, "おおい", "ooi", ["round", "round", "spread"], "お를 길게 유지해요"),
    _i("ja-t-aoiumi", "ja", 3, "あおいうみ", "aoi umi",
       ["open", "round", "spread", "neutral", "closed"], "み에서 입술을 붙여요"),
    _i("ja-t-ohayou", "ja", 3, "おはようございます", "ohayou gozaimasu",
       ["round", "open", "round", "round", "open", "closed"], "お・よ・ご는 둥글게"),

    # ---------------- 영어 (General American) ----------------
    _i("en-s-f", "en", 1, "f", "/f/", ["teeth_on_lip"], "윗니를 아랫입술에 살짝 대요", "en-s-p"),
    _i("en-s-p", "en", 1, "p", "/p/", ["closed"], "두 입술을 붙였다 터뜨려요", "en-s-f"),
    _i("en-s-v", "en", 1, "v", "/v/", ["teeth_on_lip"], "f와 같은 입모양, 목을 울려요", "en-s-b"),
    _i("en-s-b", "en", 1, "b", "/b/", ["closed"], "두 입술을 붙였다 떼요", "en-s-v"),
    _i("en-s-th", "en", 1, "th", "/θ/", ["tongue_teeth"], "혀끝을 이 사이로 살짝 내밀어요", "en-s-s"),
    _i("en-s-s", "en", 1, "s", "/s/", ["teeth_close"], "이를 가깝게, 혀는 안쪽에", "en-s-th"),
    _i("en-s-l", "en", 1, "l", "/l/", ["tongue_up"], "혀끝을 윗잇몸에 대고 입은 벌려요", "en-s-r"),
    _i("en-s-r", "en", 1, "r", "/ɹ/", ["lip_round_r"], "입술을 살짝 오므리고 혀는 닿지 않게", "en-s-l"),
    _i("en-w-fan", "en", 2, "fan", "/fæn/", ["teeth_on_lip", "open"], "f에서 윗니가 보여야 해요", "en-w-pan"),
    _i("en-w-pan", "en", 2, "pan", "/pæn/", ["closed", "open"], "p에서 입술을 완전히 붙여요", "en-w-fan"),
    _i("en-w-think", "en", 2, "think", "/θɪŋk/", ["tongue_teeth", "spread"], "th에서 혀가 보여야 해요", "en-w-sink"),
    _i("en-w-sink", "en", 2, "sink", "/sɪŋk/", ["teeth_close", "spread"], "혀를 내밀지 않아요", "en-w-think"),
    _i("en-w-light", "en", 2, "light", "/laɪt/", ["tongue_up", "open", "spread"], "l은 입을 벌린 채 시작", "en-w-right"),
    _i("en-w-right", "en", 2, "right", "/ɹaɪt/", ["lip_round_r", "open", "spread"], "r은 입술을 오므리고 시작", "en-w-light"),
    _i("en-w-very", "en", 2, "very", "/ˈvɛɹi/", ["teeth_on_lip", "spread", "lip_round_r", "spread"], "v에서 윗니를 입술에", "en-w-berry"),
    _i("en-w-berry", "en", 2, "berry", "/ˈbɛɹi/", ["closed", "spread", "lip_round_r", "spread"], "b에서 입술을 붙여요", "en-w-very"),
    _i("en-t-thankyou", "en", 3, "Thank you very much", "/θæŋk ju ˈvɛɹi mʌtʃ/",
       ["tongue_teeth", "open", "round", "teeth_on_lip", "closed"], "th와 v를 각각 확인해요"),
    _i("en-t-redlight", "en", 3, "Turn right at the red light", "/tɝn ɹaɪt æt ðə ɹɛd laɪt/",
       ["lip_round_r", "open", "tongue_teeth", "lip_round_r", "tongue_up"], "r과 l의 입술 차이"),
    _i("en-t-fivepies", "en", 3, "Five pies, please", "/faɪv paɪz pliz/",
       ["teeth_on_lip", "open", "closed", "open", "closed", "spread"], "f와 p를 번갈아 구별해요"),
)



def _sentence_items() -> tuple[Item, ...]:
    """data/sentences.json(Tatoeba)의 문장을 Lv3 문항으로. 파일이 없으면 빈 튜플."""
    from mouthlingo.learning.lexicon import GROUP_HINTS
    from mouthlingo.learning.sentences import load_sentences

    out = []
    for s in load_sentences():
        hint_group = next((g for g in s.visemes if g not in ("open", "spread", "neutral")),
                          s.visemes[0])
        out.append(Item(
            id=s.id, language=s.lang, level=Level.SENTENCE, text=s.text, reading=s.reading,
            key_visemes=tuple(s.visemes), hint=GROUP_HINTS.get(hint_group, ""),
            tags=("tatoeba",), meaning=s.translation, source=s.attribution(),
        ))
    return tuple(out)


# 직접 고른 문항 뒤에 Tatoeba 문장 문항을 붙인다
_ITEMS: tuple[Item, ...] = _BUILTIN + _sentence_items()

_BY_ID = {item.id: item for item in _ITEMS}
if len(_BY_ID) != len(_ITEMS):  # pragma: no cover - 문항 id 중복 방지
    raise RuntimeError("문항 id가 중복되었습니다")


def get_item(item_id: str) -> Item:
    """id로 문항 하나를 찾는다. 없으면 KeyError."""
    try:
        return _BY_ID[item_id]
    except KeyError:
        raise KeyError(f"없는 문항 id입니다: {item_id}") from None


def get_items(language: str, level: int | Level | None = None) -> list[Item]:
    """언어(그리고 레벨)에 맞는 문항 목록을 정해진 순서대로 돌려준다."""
    check_language(language)
    lv = Level(level) if level is not None else None
    return [it for it in _ITEMS if it.language == language and (lv is None or it.level == lv)]


def minimal_pairs(language: str, level: int | Level | None = None) -> list[tuple[Item, Item]]:
    """같은 언어 안의 최소 대립쌍 목록. 각 쌍은 한 번만 나온다."""
    pairs = []
    seen = set()
    for item in get_items(language, level):
        if item.pair is None or item.pair not in _BY_ID:
            continue
        other = _BY_ID[item.pair]
        if other.language != language:
            continue  # 다른 언어 비교용 참조(예: う ↔ 우)는 쌍에서 뺀다
        key = frozenset((item.id, other.id))
        if key not in seen:
            seen.add(key)
            pairs.append((item, other))
    return pairs


def builtin_items() -> tuple[Item, ...]:
    """직접 고른 문항만 (Tatoeba 문장 제외)."""
    return _BUILTIN


def all_items() -> tuple[Item, ...]:
    """전체 문항 (읽기 전용)."""
    return _ITEMS

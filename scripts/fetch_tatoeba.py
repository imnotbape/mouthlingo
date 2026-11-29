"""Tatoeba에서 한국어·일본어·영어 짧은 문장을 골라 data/sentences.json(Lv3 레슨)을 만든다.

    python scripts/fetch_tatoeba.py            # 받기 + 고르기 (언어마다 30문장)
    python scripts/fetch_tatoeba.py --per-language 50

Tatoeba 문장은 CC BY 2.0 FR. 문장 번호·작성자·번역 번호·번역 작성자를 함께 저장한다.
원본 덤프(영어 약 35 MB 등)는 cache/raw/에 두고 커밋하지 않는다.
영어 문장은 CMU 사전에 모든 단어가 있어야 하므로 먼저 fetch_cmudict.py가 받은 사전을 쓰고,
끝나면 부분 사전(data/cmudict_subset.json)을 다시 만든다.

고르는 기준 (언어 공통)
  * 번역이 있는 문장 (영어·일본어 → 한국어, 한국어 → 영어. 일본어는 한국어 번역이 없으면 영어)
  * 짧은 문장: 영어 2~6단어, 한국어 3~12음절, 일본어 4~16박. 숫자·로마자·따옴표 없음
  * 입모양 칸 3~12개
  * 서로 다른 핵심 입모양(입술 붙임, f·v, th, r, l, 둥글게 ...)이 많은 문장 먼저, 그다음 짧은 문장
"""
from __future__ import annotations

import argparse
import bz2
import csv
import json
import re
import sys
from pathlib import Path

from _common import DATA_DIR, RAW_DIR, ROOT, download

import fetch_cmudict
from mouthlingo.learning.lexicon import FULL_DICT_PATH, KEY_GROUPS, Lexicon, tokenize
from mouthlingo.learning.sentences import TATOEBA_LICENSE
from mouthlingo.learning.visemes import (
    hangul_groups, hangul_syllables, is_kana, kana_groups, kana_morae, to_hiragana,
)

BASE = "https://downloads.tatoeba.org/exports/per_language"
FILES = {
    "eng_sentences": f"{BASE}/eng/eng_sentences_detailed.tsv.bz2",
    "kor_sentences": f"{BASE}/kor/kor_sentences_detailed.tsv.bz2",
    "jpn_sentences": f"{BASE}/jpn/jpn_sentences_detailed.tsv.bz2",
    "jpn_transcriptions": f"{BASE}/jpn/jpn_transcriptions.tsv.bz2",
    "eng-kor_links": f"{BASE}/eng/eng-kor_links.tsv.bz2",
    "jpn-kor_links": f"{BASE}/jpn/jpn-kor_links.tsv.bz2",
    "jpn-eng_links": f"{BASE}/jpn/jpn-eng_links.tsv.bz2",
}
LANG = {"en": "eng", "ko": "kor", "ja": "jpn"}
MIN_VISEMES, MAX_VISEMES = 3, 12

csv.field_size_limit(sys.maxsize if sys.maxsize < 2**31 else 2**31 - 1)


def _path(name: str) -> Path:
    return RAW_DIR / "tatoeba" / (name + ".tsv.bz2")


def fetch(force: bool = False) -> None:
    for name, url in FILES.items():
        download(url, _path(name), force)


def _rows(name: str):
    with bz2.open(_path(name), "rt", encoding="utf-8", newline="") as f:
        yield from csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)


def _user(name: str) -> str:
    return "" if name in ("", "\\N") else name


def read_sentences(name: str, wanted: set[int] | None = None) -> dict[int, tuple[str, str]]:
    """{문장 번호: (글, 작성자)}. wanted를 주면 그 번호만."""
    out = {}
    for row in _rows(name):
        if len(row) < 4:
            continue
        sid = int(row[0])
        if wanted is None or sid in wanted:
            out[sid] = (row[2].strip(), _user(row[3]))
    return out


def read_links(name: str) -> dict[int, list[int]]:
    """{원문 번호: [번역 번호, ...]} (번호 순)."""
    out: dict[int, list[int]] = {}
    for row in _rows(name):
        if len(row) >= 2:
            out.setdefault(int(row[0]), []).append(int(row[1]))
    for v in out.values():
        v.sort()
    return out


_FURIGANA = re.compile(r"\[([^\]|]*)((?:\|[^\]|]*)+)\]")


def furigana_reading(transcription: str) -> str:
    """'[私|わたし]は[学生|がく|せい]です。' → 'わたしはがくせいです。'"""
    return _FURIGANA.sub(lambda m: m.group(2).replace("|", ""), transcription)


def read_readings() -> dict[int, str]:
    """{일본어 문장 번호: 히라가나 읽기}."""
    out = {}
    for row in _rows("jpn_transcriptions"):
        if len(row) >= 5 and row[2] == "Hrkt":
            out[int(row[0])] = to_hiragana(furigana_reading(row[4]))
    return out


# ---------------------------------------------------------------- 고르기
_EN_OK = re.compile(r"^[A-Z][A-Za-z' ,]*[.?!]$")
_KO_OK = re.compile(r"^[가-힣 ,]+[.?!]?$")
_JA_BAD = re.compile(r"[A-Za-z0-9０-９Ａ-Ｚａ-ｚ「」『』\"'（）()・]")


# Tatoeba에 자주 나오는 사람 이름과 거친 표현이 든 문장은 뺀다
_SKIP = re.compile(
    r"\b(Tom|Mary|John|Ken|Jack|Mike|Bill)\b|톰|메리|존|トム|メアリー|ジョン"
    r"|\b(kill\w*|blood|dead|die[sd]?|hate|stupid|fools?|liars?|damn\w*|fuck\w*|shit\w*|hell|funeral|sore)\b"
    r"|죽|살인|바보|망할|씨발|殺|殴|死|馬鹿|バカ|めんど",
    re.IGNORECASE,
)


def _rank(groups: list[str], length: int, sid: int) -> tuple:
    distinct_key = len(set(groups) & KEY_GROUPS)
    return (-distinct_key, length, sid)


def english_candidates(lexicon: Lexicon) -> list[dict]:
    links = read_links("eng-kor_links")
    texts = read_sentences("eng_sentences", set(links))
    out = []
    for sid, (text, author) in texts.items():
        if not _EN_OK.match(text):
            continue
        words = tokenize(text)
        raw_words = text.rstrip(".?!").replace(",", "").split()
        if not 2 <= len(words) <= 6:
            continue
        if any(w[0].isupper() and w != "I" for w in raw_words[1:]):
            continue  # 사람·장소 이름이 든 문장은 뺀다
        if not all(w in lexicon for w in words):
            continue
        from mouthlingo.learning.lexicon import text_groups
        groups = text_groups(text, lexicon)
        if MIN_VISEMES <= len(groups) <= MAX_VISEMES:
            out.append(dict(sid=sid, text=text, author=author, reading="", groups=groups,
                            rank=_rank(groups, len(words), sid), links=links[sid]))
    return out


def korean_candidates() -> list[dict]:
    links = read_links("eng-kor_links")
    reverse: dict[int, list[int]] = {}
    for eng, kors in links.items():
        for k in kors:
            reverse.setdefault(k, []).append(eng)
    texts = read_sentences("kor_sentences")
    out = []
    for sid, (text, author) in texts.items():
        if sid not in reverse or not _KO_OK.match(text):
            continue
        n = hangul_syllables(text)
        groups = hangul_groups(text)
        if 3 <= n <= 12 and MIN_VISEMES <= len(groups) <= MAX_VISEMES:
            out.append(dict(sid=sid, text=text, author=author, reading="", groups=groups,
                            rank=_rank(groups, n, sid), links=sorted(reverse[sid])))
    return out


def japanese_candidates() -> list[dict]:
    kor = read_links("jpn-kor_links")
    eng = read_links("jpn-eng_links")
    readings = read_readings()
    texts = read_sentences("jpn_sentences", set(kor) | set(eng))
    out = []
    for sid, (text, author) in texts.items():
        reading = readings.get(sid, "")
        if not reading or _JA_BAD.search(text) or not is_kana(reading):
            continue
        reading = re.sub(r"\s+", "", reading)
        n = kana_morae(reading)
        groups = kana_groups(reading)
        if not (4 <= n <= 16 and MIN_VISEMES <= len(groups) <= MAX_VISEMES):
            continue
        has_kor = sid in kor
        rank = (0 if has_kor else 1,) + _rank(groups, n, sid)
        out.append(dict(sid=sid, text=text, author=author, reading=reading, groups=groups,
                        rank=rank, links=kor[sid] if has_kor else eng[sid],
                        link_lang="ko" if has_kor else "en"))
    return out


def _norm(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())


def pick(candidates: list[dict], n: int) -> list[dict]:
    """순위대로 n개. 글자만 같은 중복 문장은 하나만."""
    seen, out = set(), []
    for c in sorted(candidates, key=lambda c: c["rank"]):
        if _SKIP.search(c["text"]):
            continue
        key = _norm(c["text"])
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
        if len(out) == n:
            break
    return out


def build(per_language: int = 30) -> Path:
    if not FULL_DICT_PATH.exists():
        fetch_cmudict.fetch()
    lexicon = Lexicon.from_cmudict(FULL_DICT_PATH)

    chosen = {
        "en": (pick(english_candidates(lexicon), per_language), "ko"),
        "ko": (pick(korean_candidates(), per_language), "en"),
        "ja": (pick(japanese_candidates(), per_language), None),
    }
    # 번역 글은 번역 언어 덤프에서 찾는다
    need = {"kor": set(), "eng": set()}
    for lang, (rows, link_lang) in chosen.items():
        for r in rows:
            r["link_lang"] = r.get("link_lang") or link_lang
            need[LANG[r["link_lang"]]].add(r["links"][0])
    trans = {**read_sentences("kor_sentences", need["kor"]),
             **read_sentences("eng_sentences", need["eng"])}

    sentences = []
    for lang, (rows, _) in chosen.items():
        rows.sort(key=lambda r: (len(r["groups"]), r["sid"]))  # 쉬운(짧은) 문장부터
        for r in rows:
            tid = r["links"][0]
            ttext, tauthor = trans.get(tid, ("", ""))
            sentences.append({
                "id": f"{lang}-t-tb{r['sid']}",
                "lang": lang,
                "text": r["text"],
                "reading": r["reading"],
                "visemes": r["groups"],
                "tatoeba_id": r["sid"],
                "author": r["author"],
                "translation": {"lang": r["link_lang"], "text": ttext,
                                "tatoeba_id": tid, "author": tauthor},
            })
        print(f"{lang}: {len(rows)}문장")

    doc = {
        "_source": "Tatoeba (https://tatoeba.org), downloads.tatoeba.org/exports/per_language",
        "_license": f"{TATOEBA_LICENSE} (https://creativecommons.org/licenses/by/2.0/fr/). "
                    "문장마다 tatoeba_id와 author로 출처를 표기한다.",
        "_설명": "Lv3 짧은 문장 레슨. visemes는 입모양 그룹 순서(items.py 이름). "
                 "scripts/fetch_tatoeba.py로 다시 만든다.",
        "sentences": sentences,
    }
    path = DATA_DIR / "sentences.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"→ {path.relative_to(ROOT)}")
    fetch_cmudict.build_subset()
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-language", type=int, default=30, help="언어마다 고를 문장 수")
    ap.add_argument("--force", action="store_true", help="이미 받은 파일도 다시 받기")
    args = ap.parse_args()
    fetch(args.force)
    build(args.per_language)


if __name__ == "__main__":
    main()

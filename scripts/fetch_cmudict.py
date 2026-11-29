"""CMU Pronouncing Dictionary를 받아 앱에서 쓰는 단어만 data/cmudict_subset.json으로 만든다.

    python scripts/fetch_cmudict.py              # 받기 + 부분 사전 만들기
    python scripts/fetch_cmudict.py --words my.txt   # 한 줄에 한 단어씩 더 넣기

원본 cmudict.dict(약 3.6 MB)는 cache/에 두고 커밋하지 않는다.
부분 사전에는 items.py 영어 문항, data/words.json, data/sentences.json 영어 문장의 단어가 들어간다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _common import DATA_DIR, RAW_DIR, ROOT, download

from mouthlingo.learning.lexicon import FULL_DICT_PATH, SUBSET_PATH, Lexicon, tokenize

DICT_URL = "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict"
LICENSE_URL = "https://raw.githubusercontent.com/cmusphinx/cmudict/master/LICENSE"
LICENSE_PATH = RAW_DIR / "cmudict_LICENSE.txt"


def fetch(force: bool = False) -> Path:
    download(DICT_URL, FULL_DICT_PATH, force)
    download(LICENSE_URL, LICENSE_PATH, force)
    return FULL_DICT_PATH


def app_words(extra: list[str] = ()) -> set[str]:
    """앱이 쓰는 영어 단어 모음."""
    from mouthlingo.learning.items import builtin_items

    words: set[str] = set()
    for item in builtin_items():
        if item.language == "en":
            words.update(tokenize(item.text))
    words_json = json.loads((DATA_DIR / "words.json").read_text(encoding="utf-8"))
    words.update(w.split(":", 1)[1] for w in words_json["words"] if w.startswith("en:"))
    sentences = DATA_DIR / "sentences.json"
    if sentences.exists():
        for s in json.loads(sentences.read_text(encoding="utf-8"))["sentences"]:
            if s["lang"] == "en":
                words.update(tokenize(s["text"]))
    for w in extra:
        words.update(tokenize(w))
    return words


def build_subset(extra: list[str] = ()) -> Path:
    """부분 사전을 data/cmudict_subset.json으로 쓴다."""
    full = Lexicon.from_cmudict(FULL_DICT_PATH)
    words = app_words(extra)
    found = {w: full.pronunciations(w) for w in sorted(words) if w in full}
    missing = sorted(words - found.keys())
    license_text = LICENSE_PATH.read_text(encoding="utf-8") if LICENSE_PATH.exists() else ""
    doc = {
        "_source": "CMU Pronouncing Dictionary (cmudict.dict), " + DICT_URL,
        "_license": "BSD-2-Clause 형식. 아래 원문 저작권 고지를 유지해야 함.\n" + license_text,
        "_설명": "앱에서 쓰는 단어만 뽑은 부분 사전. 발음은 ARPAbet, 모음 뒤 숫자는 강세. "
                 "scripts/fetch_cmudict.py로 다시 만든다.",
        "words": found,
    }
    SUBSET_PATH.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"부분 사전: {len(found)}단어 → {SUBSET_PATH.relative_to(ROOT)}")
    if missing:
        print(f"사전에 없는 단어 {len(missing)}개: {', '.join(missing[:20])}")
    return SUBSET_PATH


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--words", type=Path, help="더 넣을 단어 목록 파일 (한 줄에 하나)")
    ap.add_argument("--force", action="store_true", help="이미 받은 파일도 다시 받기")
    args = ap.parse_args()
    fetch(args.force)
    extra = args.words.read_text(encoding="utf-8").split() if args.words else []
    build_subset(extra)


if __name__ == "__main__":
    main()

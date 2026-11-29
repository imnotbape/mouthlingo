"""Lv3 문장 레슨 데이터: Tatoeba에서 고른 짧은 문장 (data/sentences.json).

Tatoeba (https://tatoeba.org) 문장은 CC BY 2.0 FR 라이선스다.
문장마다 Tatoeba 번호와 작성자를 남기고, 화면에도 출처를 보여 줘야 한다 (attribution()).
파일은 scripts/fetch_tatoeba.py로 만든다. 파일이 없으면 빈 목록을 돌려준다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from mouthlingo.learning.levels import check_language

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SENTENCES_PATH = DATA_DIR / "sentences.json"
TATOEBA_LICENSE = "CC BY 2.0 FR"


@dataclass(frozen=True)
class Sentence:
    """Tatoeba 문장 하나."""

    id: str                 # 문항 id, 예: "en-t-tb1234"
    lang: str
    text: str
    reading: str            # 일본어 가나 읽기 (다른 언어는 빈 문자열)
    visemes: tuple          # 입모양 그룹 순서
    tatoeba_id: int
    author: str
    translation: str = ""
    translation_lang: str = ""
    translation_id: int | None = None
    translation_author: str = ""

    @property
    def url(self) -> str:
        return f"https://tatoeba.org/sentences/show/{self.tatoeba_id}"

    def attribution(self) -> str:
        """화면·내보내기에 붙일 출처 한 줄."""
        who = self.author or "익명"
        line = f"Tatoeba #{self.tatoeba_id} ({who}), {TATOEBA_LICENSE}"
        if self.translation_id:
            line += f" · 번역 #{self.translation_id} ({self.translation_author or '익명'})"
        return line


def _from_dict(d: dict) -> Sentence:
    tr = d.get("translation") or {}
    return Sentence(
        id=d["id"], lang=d["lang"], text=d["text"], reading=d.get("reading", ""),
        visemes=tuple(d["visemes"]), tatoeba_id=int(d["tatoeba_id"]),
        author=d.get("author") or "",
        translation=tr.get("text", ""), translation_lang=tr.get("lang", ""),
        translation_id=tr.get("tatoeba_id"), translation_author=tr.get("author") or "",
    )


def load_sentences(path: str | Path | None = None, language: str | None = None) -> list[Sentence]:
    """문장 목록. language를 주면 그 언어만."""
    path = Path(path) if path else SENTENCES_PATH
    if not path.exists():
        return []
    if language is not None:
        check_language(language)
    doc = json.loads(path.read_text(encoding="utf-8"))
    out = [_from_dict(d) for d in doc["sentences"]]
    return [s for s in out if language is None or s.lang == language]

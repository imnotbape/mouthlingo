"""Gemini API 도우미: 문항별 피드백 문장과 레슨(연습 문항) 생성.

- 키는 .env 의 GEMINI_API_KEY 에서 읽는다 (python-dotenv).
- Gemini 에는 텍스트(점수·틀린 구간)와 선택적으로 녹음 음성만 보낸다.
  얼굴 영상/이미지는 절대 보내지 않는다.
- 키가 없거나, 네트워크 오류, 할당량 초과 등 어떤 실패가 나도
  예외를 밖으로 던지지 않고 오프라인 기본 문장/문항으로 대체한다.
"""
from __future__ import annotations

import json
import logging
import os
import re

from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger(__name__)

# 무료 등급에서 쓸 수 있는 텍스트 모델. .env 의 GEMINI_TEXT_MODEL 로 바꿀 수 있다.
DEFAULT_TEXT_MODEL = "gemini-flash-latest"

LANG_NAMES = {"ko": "한국어", "ja": "일본어", "en": "영어(General American)"}

# generate_lesson 전용 난이도 구분 (앱 레벨 1~3 과 다름. 앱 레슨은 learning.items 문항을 쓴다)
LEVEL_KINDS = {1: "기초 모음", 2: "자음 입모양", 3: "단어", 4: "짧은 문장"}

PASS_SCORE = 70
RETRY_SCORE = 50

_client = None
_client_ready = False


def text_model() -> str:
    """사용할 텍스트 모델 이름."""
    return os.getenv("GEMINI_TEXT_MODEL") or DEFAULT_TEXT_MODEL


def get_client():
    """google-genai 클라이언트 반환. 키가 없거나 라이브러리를 못 쓰면 None."""
    global _client, _client_ready
    if _client_ready:
        return _client
    _client_ready = True
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        log.info("GEMINI_API_KEY 없음: 오프라인 모드로 동작")
        return None
    try:
        from google import genai
        # TTS(speech_config)는 v1beta 에만 있어서 v1beta 로 고정 (텍스트 생성도 v1beta 에서 동작)
        _client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
    except Exception as e:  # 라이브러리 미설치 등
        log.warning("Gemini 클라이언트 생성 실패: %s", e)
        _client = None
    return _client


def reset_client():
    """캐시된 클라이언트를 버린다 (테스트나 키 변경 후 사용)."""
    global _client, _client_ready
    _client, _client_ready = None, False


def is_available() -> bool:
    """Gemini 를 쓸 수 있는 상태인지 (키 존재 여부 기준)."""
    return get_client() is not None


def _generate(contents, client=None, **config) -> str | None:
    """generate_content 를 호출해 텍스트를 돌려준다. 실패하면 None."""
    client = client or get_client()
    if client is None:
        return None
    try:
        resp = client.models.generate_content(
            model=text_model(), contents=contents, config=config or None
        )
        text = (getattr(resp, "text", None) or "").strip()
        return text or None
    except Exception as e:  # 네트워크 끊김, 할당량(429), 잘못된 키 등
        log.warning("Gemini 호출 실패, 오프라인으로 대체: %s", e)
        return None


# ---------------------------------------------------------------- 피드백

def score_band(score: float) -> str:
    """점수 구간: pass(70 이상), close(50~70), retry(50 미만)."""
    if score >= PASS_SCORE:
        return "pass"
    if score >= RETRY_SCORE:
        return "close"
    return "retry"


def offline_feedback(target: str, score: float, wrong_segment: str | None = None,
                     tips: list[str] | None = None) -> str:
    """네트워크 없이 쓰는 기본 피드백 문장.

    tips: learning.coaching 이 고른 소리별 고칠 점 문장. 있으면 일반 문장 대신 그대로 보여 준다.
    """
    band = score_band(score)
    s = round(score)
    if tips:
        head = {"pass": f"'{target}' {s}점, 통과예요!",
                "close": f"'{target}' {s}점, 거의 다 왔어요.",
                "retry": f"'{target}' {s}점, 한 번 더 해 볼까요?"}[band]
        return head + "\n" + "\n".join(f"• {t}" for t in tips)
    if band == "pass":
        return f"'{target}' {s}점, 통과예요! 입모양이 목표와 잘 맞았어요."
    seg = f" 특히 '{wrong_segment}' 부분의 입모양을 거울 보듯 천천히 다시 해 보세요." if wrong_segment else ""
    if band == "close":
        return f"'{target}' {s}점, 거의 다 왔어요.{seg}"
    return f"'{target}' {s}점, 한 번 더 해 볼까요? 시범 영상을 보고 입을 더 크게 움직여 보세요.{seg}"


def feedback_text(
    target: str,
    score: float,
    wrong_segment: str | None = None,
    lang: str = "en",
    audio_wav: bytes | None = None,
    client=None,
    tips: list[str] | None = None,
) -> str:
    """문항 하나에 대한 짧은 코칭 문장을 한국어로 만든다.

    target: 목표 단어/소리, score: 0~100 입모양 점수,
    wrong_segment: 점수가 낮았던 구간(예: 'th', 'ㅂ'), lang: 학습 언어 코드,
    audio_wav: 녹음한 발음(WAV 바이트, 선택). 영상/이미지는 받지 않는다.
    tips: 프로그램이 입모양 특징으로 찾은 고칠 점(한국어 문장). Gemini 는 내용은 그대로 두고
        말투만 다듬는다. 실패하면 offline_feedback 이 tips 를 그대로 보여 준다.
    """
    lang_name = LANG_NAMES.get(lang, lang)
    prompt = (
        "너는 외국어 발음 입모양 코치야. 학습자가 웹캠 앞에서 발음했고, "
        "프로그램이 입술 랜드마크로 입모양 점수를 매겼어.\n"
        f"- 학습 언어: {lang_name}\n- 목표: {target}\n- 입모양 점수: {round(score)}/100 "
        f"(70 이상 통과, 50~70 아쉬움, 50 미만 재도전)\n"
        f"- 점수가 낮은 구간: {wrong_segment or '없음'}\n"
        + (("- 프로그램이 입모양을 재서 찾은 고칠 점 (이 내용을 그대로 살려 말하고, 없는 문제를 지어내지 마):\n"
            + "".join(f"  · {t}\n" for t in tips)) if tips else "")
        + ("- 함께 보낸 녹음 음성도 참고해서 발음을 짚어 줘.\n" if audio_wav else "")
        + "입술·턱·혀 위치를 기준으로 한국어 2문장 이내, 친근한 말투로 피드백해 줘. "
        "점수 숫자를 그대로 반복하지 말고 바로 고칠 수 있는 팁 하나를 줘."
    )
    contents: list = [prompt]
    if audio_wav:
        try:
            from google.genai import types
            contents.append(types.Part.from_bytes(data=audio_wav, mime_type="audio/wav"))
        except Exception as e:
            log.warning("음성 첨부 실패, 텍스트만 전송: %s", e)
    text = _generate(contents, client=client)
    return text or offline_feedback(target, score, wrong_segment, tips)


# ---------------------------------------------------------------- 레슨 생성

OFFLINE_LESSONS: dict[str, dict[int, list[dict]]] = {
    "ko": {
        1: [{"text": "아", "hint": "입을 크게 세로로 벌려요"}, {"text": "오", "hint": "입술을 동그랗게 모아요"},
            {"text": "우", "hint": "입술을 앞으로 내밀어요"}, {"text": "이", "hint": "입꼬리를 옆으로 당겨요"},
            {"text": "으", "hint": "입술을 평평하게 살짝 벌려요"}],
        2: [{"text": "바", "hint": "두 입술을 붙였다 떼요"}, {"text": "마", "hint": "입술을 다물고 콧소리"},
            {"text": "파", "hint": "입술을 세게 터뜨려요"}, {"text": "사", "hint": "이를 살짝 보이며 바람을 내요"}],
        3: [{"text": "사과", "hint": "'사'에서 이, '과'에서 입술 모으기"}, {"text": "바다", "hint": "입술 닫힘 → 크게 벌림"},
            {"text": "우유", "hint": "입술을 계속 앞으로"}, {"text": "모자", "hint": "동그랗게 → 크게"}],
        4: [{"text": "안녕하세요", "hint": "또박또박 끊어서"}, {"text": "감사합니다", "hint": "'합'에서 입술을 닫아요"},
            {"text": "만나서 반가워요", "hint": "'만', '반'의 입술 닫힘"}],
    },
    "ja": {
        1: [{"text": "あ", "hint": "입을 자연스럽게 벌려요"}, {"text": "い", "hint": "입꼬리를 살짝 옆으로"},
            {"text": "う", "hint": "한국어 '우'보다 입술을 덜 내밀어요"}, {"text": "え", "hint": "입을 반쯤 벌려요"},
            {"text": "お", "hint": "입술을 둥글게"}],
        2: [{"text": "ば", "hint": "두 입술을 붙였다 떼요"}, {"text": "ま", "hint": "입술을 다물고 콧소리"},
            {"text": "ふ", "hint": "윗니 대신 두 입술 사이로 바람"}, {"text": "わ", "hint": "입술을 살짝 모았다 벌려요"}],
        3: [{"text": "さくら", "hint": "'く'에서 입술 힘을 빼요"}, {"text": "みず", "hint": "입술 닫힘 → 옆으로"},
            {"text": "ありがとう", "hint": "'とう'는 길게 둥글게"}],
        4: [{"text": "おはようございます", "hint": "'よう', 'ござ'에서 입 모양 변화"},
            {"text": "はじめまして", "hint": "'め', 'ま'에서 입술 닫힘"}],
    },
    "en": {
        1: [{"text": "/iː/ (see)", "hint": "입꼬리를 옆으로 길게"}, {"text": "/æ/ (cat)", "hint": "입을 크게, 턱을 아래로"},
            {"text": "/uː/ (food)", "hint": "입술을 동그랗게 내밀어요"}, {"text": "/ɑː/ (father)", "hint": "입을 세로로 크게"}],
        2: [{"text": "/θ/ (think)", "hint": "혀끝을 윗니 사이로 살짝 내밀어요"}, {"text": "/f/ (fish)", "hint": "윗니로 아랫입술을 살짝 물어요"},
            {"text": "/v/ (very)", "hint": "/f/ 입모양에 목소리를 더해요"}, {"text": "/w/ (water)", "hint": "입술을 동그랗게 모았다 펴요"}],
        3: [{"text": "thank", "hint": "혀를 내밀었다가 입을 크게"}, {"text": "very", "hint": "윗니가 아랫입술에 닿아요"},
            {"text": "world", "hint": "입술을 둥글게 시작해요"}, {"text": "apple", "hint": "/æ/에서 턱을 내려요"}],
        4: [{"text": "Thank you very much.", "hint": "th, v 입모양을 정확히"},
            {"text": "Where is the water?", "hint": "w 에서 입술을 모아요"}],
    },
}


def offline_lesson(lang: str, level: int, n: int = 5) -> list[dict]:
    """미리 준비한 문항에서 n개를 고른다."""
    items = OFFLINE_LESSONS.get(lang, OFFLINE_LESSONS["en"])
    level = min(max(level, 1), max(items))  # 범위를 벗어나면 가까운 레벨로
    return [dict(x) for x in items[level][:n]]


def _parse_items(text: str) -> list[dict]:
    """모델 응답에서 [{"text":..., "hint":...}] JSON 목록을 꺼낸다."""
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for d in data if isinstance(data, list) else []:
        if isinstance(d, dict) and str(d.get("text", "")).strip():
            out.append({"text": str(d["text"]).strip(), "hint": str(d.get("hint", "")).strip()})
    return out


def generate_lesson(lang: str, level: int, n: int = 5, topic: str | None = None, client=None) -> list[dict]:
    """언어·레벨에 맞는 연습 문항 n개를 만든다. 실패하면 오프라인 문항.

    반환: [{"text": 발음할 글자/단어/문장, "hint": 한국어 입모양 힌트}, ...]
    """
    kind = LEVEL_KINDS.get(level, "단어")
    prompt = (
        f"{LANG_NAMES.get(lang, lang)} 발음 입모양 연습 문항을 {n}개 만들어 줘. "
        f"레벨 {level}: {kind}. " + (f"주제: {topic}. " if topic else "")
        + "입술 모양 차이가 눈에 잘 보이는 것(입술 닫힘, 둥글게 모으기, 크게 벌리기, 이 보이기)을 골라 줘. "
        'JSON 배열만 출력: [{"text": "발음할 내용", "hint": "한국어 입모양 힌트 한 줄"}]'
    )
    text = _generate([prompt], client=client, response_mime_type="application/json")
    items = _parse_items(text) if text else []
    if not items:
        return offline_lesson(lang, level, n)
    return items[:n]


"""음성 출력: Gemini TTS 우선, 실패하면 pyttsx3 오프라인 음성으로 대체.

- 한 번 만든 음성은 cache/tts/ 에 WAV 로 저장해 두고 다시 요청하지 않는다.
  캐시 키 = 텍스트 + 언어 + 목소리 + 모델.
- 키 없음, 네트워크 끊김, 할당량 초과면 조용히 pyttsx3 로 넘어간다.
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import wave
from pathlib import Path

from mouthlingo.services import gemini

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "cache" / "tts"

# 무료 등급이 있는 TTS 모델. .env 의 GEMINI_TTS_MODEL 로 바꿀 수 있다.
DEFAULT_TTS_MODEL = "gemini-3.1-flash-tts-preview"
DEFAULT_VOICE = "Kore"

# Gemini TTS 원시 PCM 형식 (헤더 없이 올 때)
PCM_RATE, PCM_WIDTH, PCM_CHANNELS = 24000, 2, 1

# pyttsx3 에서 언어별 목소리를 찾을 때 쓰는 단서
_PYTTSX3_HINTS = {"ko": ("ko", "korean", "heami"), "ja": ("ja", "japanese", "haruka"),
                  "en": ("en_us", "en-us", "english", "zira", "david")}


def tts_model() -> str:
    """사용할 TTS 모델 이름."""
    return os.getenv("GEMINI_TTS_MODEL") or DEFAULT_TTS_MODEL


def cache_path(text: str, lang: str, voice: str = DEFAULT_VOICE, model: str | None = None) -> Path:
    """텍스트·언어·목소리·모델로 캐시 파일 경로를 만든다."""
    key = "|".join([text, lang, voice, model or tts_model()])
    return CACHE_DIR / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:24]}.wav"


def pcm_to_wav(pcm: bytes, rate: int = PCM_RATE, width: int = PCM_WIDTH, channels: int = PCM_CHANNELS) -> bytes:
    """헤더 없는 PCM 을 WAV 바이트로 감싼다."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _ensure_wav(data: bytes) -> bytes:
    """모델이 WAV 를 주면 그대로, 원시 PCM 이면 WAV 로 감싼다."""
    return data if data[:4] == b"RIFF" else pcm_to_wav(data)


def gemini_tts(text: str, voice: str = DEFAULT_VOICE, client=None) -> bytes | None:
    """Gemini TTS 로 WAV 바이트를 만든다. 실패하면 None."""
    client = client or gemini.get_client()
    if client is None or not text.strip():
        return None
    try:
        resp = client.models.generate_content(
            model=tts_model(),
            contents=text,
            config={
                "response_modalities": ["AUDIO"],
                "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": voice}}},
            },
        )
        data = resp.candidates[0].content.parts[0].inline_data.data
        return _ensure_wav(data) if data else None
    except Exception as e:  # 네트워크, 할당량(429), 모델 이름 변경 등
        log.warning("Gemini TTS 실패, 오프라인 음성으로 대체: %s", e)
        return None


def synthesize(text: str, lang: str = "ko", voice: str = DEFAULT_VOICE, client=None) -> Path | None:
    """캐시 또는 Gemini TTS 로 WAV 파일을 준비해 경로를 돌려준다. 실패하면 None."""
    path = cache_path(text, lang, voice)
    if path.exists() and path.stat().st_size > 44:
        return path
    wav = gemini_tts(text, voice=voice, client=client)
    if not wav:
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(wav)
    except OSError as e:
        log.warning("TTS 캐시 저장 실패: %s", e)
        return None
    return path


def play_wav(path: Path, block: bool = True) -> bool:
    """WAV 파일을 sounddevice 로 재생한다. 실패하면 False."""
    try:
        import numpy as np
        import sounddevice as sd
        with wave.open(str(path), "rb") as w:
            frames = w.readframes(w.getnframes())
            rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        if width != 2:
            return False
        audio = np.frombuffer(frames, dtype=np.int16).reshape(-1, ch)
        sd.play(audio, rate)
        if block:
            sd.wait()
        return True
    except Exception as e:  # PortAudio 없음, 출력 장치 없음 등
        log.warning("WAV 재생 실패: %s", e)
        return False


def speak_offline(text: str, lang: str = "ko") -> bool:
    """pyttsx3 로 바로 읽어 준다. 실패하면 False."""
    try:
        import pyttsx3
        engine = pyttsx3.init()
        hints = _PYTTSX3_HINTS.get(lang, ())
        for v in engine.getProperty("voices") or []:
            ident = " ".join([str(v.id), str(v.name), " ".join(map(str, getattr(v, "languages", []) or []))]).lower()
            if any(h in ident for h in hints):
                engine.setProperty("voice", v.id)
                break
        engine.say(text)
        engine.runAndWait()
        return True
    except Exception as e:
        log.warning("pyttsx3 음성 출력 실패: %s", e)
        return False


def speak(text: str, lang: str = "ko", voice: str = DEFAULT_VOICE, client=None) -> str:
    """텍스트를 읽어 준다. 사용한 방식을 돌려준다: 'gemini' | 'offline' | 'none'."""
    path = synthesize(text, lang, voice, client=client)
    if path and play_wav(path):
        return "gemini"
    if speak_offline(text, lang):
        return "offline"
    return "none"
